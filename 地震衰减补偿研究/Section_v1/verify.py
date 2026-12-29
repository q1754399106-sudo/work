from evaluate import *
from scipy.io import loadmat
import zipfile
with (ROOT/'scores.csv').open() as f:
    table={(r['section'],r['method'],r['region']):[float(r[k]) for k in ('snr_db','correlation','norm_ratio')] for r in csv.DictReader(f)}
for name in ('control','marmousi'):
    d=load_case(name)
    folder=ROOT/name
    mat=loadmat(folder/'section.mat')
    for k in ['observed','reference','attenuated','noise']:
        np.testing.assert_array_equal(mat[k],d[k])
    np.testing.assert_array_equal(d['observed'],np.load(folder/'observed.npy'))
    np.savez_compressed(folder/'masks.npz',**masks(d))
    out=np.load(folder/'results.npz')
    for key in out.files:
        for area,*values in assess(d,out[key]):
            np.testing.assert_allclose(values,table[name,key,area],atol=1e-6)
print(len(table),'scores verified')
with zipfile.ZipFile(ROOT/'Section_v1.zip','w',zipfile.ZIP_DEFLATED) as z:
    for f in ROOT.rglob('*'):
        if f.is_file() and f.suffix in ['.csv','.py','.md','.png','.npz','.mat','.npy'] and not f.stem.endswith('_preview'):
            z.write(f,f.relative_to(ROOT.parent))
with zipfile.ZipFile(ROOT/'Section_v1.zip') as z:
    assert z.testzip() is None
