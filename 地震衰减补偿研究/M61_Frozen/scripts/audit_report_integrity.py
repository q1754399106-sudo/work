import numpy as np, csv,json,hashlib
from pathlib import Path
from run import check
check()
meta=json.load(open('data/test_meta.json'))
assert len({r['refl_sha256'] for r in meta})==96
def read(file):
    with open('results/'+file+'.csv') as f:return list(csv.DictReader(f))
D={}
for seed in ['61001','61002','61003']:
    for a in read(seed):
        i=int(a['parent'])
        assert a['seed']==seed and meta[i]['regime']==int(a['regime']) and meta[i]['start']==int(a['start'])
        key=(seed,i,a['model'],a['arm'])
        assert key not in D
        D[key]=np.array([float(a[k]) for k in ['snr','phase','noise','beta','prefix_ms','change','deep']])
assert len(D)==3456
def group(s,m,k):
    return np.array([[D[str(seed),i,m,k] for i in range(s*24,s*24+24)] for seed in (61001,61002,61003)])
means=read('means')
assert len(means)==48
for r in means:
    s=int(r['ms'])//128
    a=group(s,r['model'],r['arm'])
    assert np.allclose(a.mean((0,1)),[float(r[k]) for k in ['snr','phase','noise','beta','prefix_ms','change','deep']])
    assert np.array_equal(a[:,:,3:5],group(s,r['model'],'raw')[:,:,3:5])
    if s==0:assert np.array_equal(group(s,r['model'],'equiv'),group(s,r['model'],'first'))
for s in [0,32,64,96]:
    z=np.load(f'results/case{s}.npz')
    for k in ['raw','constant','first','equiv','history','outside']:
        snr=20*np.log10(np.linalg.norm(z['truth'])/np.linalg.norm(z[k]-z['truth']))
        assert abs(snr-D['61001',s//32*24,'E',k][0])<1e-4
rng=np.random.default_rng(61228002)
for s in range(4):
    ix=np.hstack([rng.integers(i,i+6,size=(10000,6)) for i in range(0,24,6)])
    for r in read('paired'):
        if int(r['ms'])!=s*128:continue
        a,b=[group(s,r['model'],r[k]) for k in ('arm','ref')]
        for i,m in enumerate(['snr','phase','noise','tail']):
            if m=='tail':
                def tail(x):return np.partition(x[:,:,0][:,ix],2,axis=2)[:,:,:3].mean((0,2))
                v=tail(a)-tail(b)
            else:v=(a-b)[:,:,i].mean(0)[ix].mean(1)
            assert np.allclose(np.percentile(v,[2.5,97.5]),[float(r[m+'_lo']),float(r[m+'_hi'])])
for name in ['E','F52']:
    assert group(2,name,'equiv')[:,:,5].min()>0
print('PASS 12 frozen weights, 96 parents, 3456 records, 48 means, 56 paired contrasts, four example arrays, bootstrap intervals')
