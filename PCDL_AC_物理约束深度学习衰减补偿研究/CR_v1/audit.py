from analyze import *
from scipy.signal import hilbert
assert len(data)==452
C=np.load(p/'priors.npz')
for m in models:np.linalg.cholesky(C[m])
np.testing.assert_allclose(np.diag(C['D']),np.diag(C['Full']))
np.testing.assert_allclose(np.diag(C['Lag']),1)
base={r['case']:r for r in csv.DictReader(open(p.parent/'A81_QBias/summary.csv')) if r['model']=='B0_CG_fixed'}
for case in base:
    for k in ['Q','SNR','phase']:
        assert abs(data[case,'I',30][k]-float(base[case]['phase_deg' if k=='phase' else k]))<1e-4
rng=np.random.default_rng(180221);s=np.arange(501)*.002;b=(np.pi*30*(s[:,None]-s[None,:]))**2
w=(1-2*b)*np.exp(-b)
refs={}
for i in range(10):
    v=rng.normal(size=(501,128));rng.normal(size=(501,128))
    for m in ['I','Lag']:refs['P'+m+str(i)]=w@np.linalg.cholesky(C[m])@v
for case in base:
    refs[case]=np.load(p.parent/'Section_v1'/case/'section.npz')['reference'] if len(case)>2 else np.load(p.parent/'A81_QBias/data'/(case+'.npz'))['x']
for (case,m,f),r in data.items():
    z=np.load(p/'out'/f'{case}_{m}_{f}.npy');x=refs[case]
    assert abs(abs(r['Q']-r['true'])-r['mae'])<1e-7
    for k,j in [('SNR',0),('deep',350)]:
        assert abs(20*np.log10(np.linalg.norm(x[j:])/np.linalg.norm(x[j:]-z[j:]))-r[k])<1e-7
print('PASS',len(data),len(refs),len(base))
