"""Verify matched budgets, identities, and reproduce one example per network."""
from validation import *
from matched import completed
from refit import FLAGS

def read(name):
    with (OUT/(name+'.csv')).open() as f:return list(csv.DictReader(f))
def check():
    for file,n in [('standard',30),('external',36),('repeat',54),('field',9),('packet',72),('colored',24)]:
        rows=read(file)
        assert len(rows)==n,(file,len(rows))
        assert all(np.isfinite(float(v)) for r in rows for k,v in r.items() if k not in ('section','model') and v!='')
        unique={(r.get('section'),r.get('model'),int(float(r['seed'])),r.get('trial')) for r in rows}
        assert len(unique)==n
    for k in FLAGS:
        for s in SEEDS:
            log=read(f'{k}_{s}')
            assert [int(r['step']) for r in log]==[1,20,150,300,450,600,750]
            state=torch.load(OUT/f'{k}_{s}.pt',weights_only=True,map_location='cpu')
            assert state['step']==int(min(log,key=lambda r:float(r['validation']))['step'])
            completed(k,s)
    w=np.array([float(r['delta']) for r in read('packet')]).reshape(3,-1).mean(0)
    ci=np.quantile(np.random.default_rng(928).choice(w,(10000,24)).mean(1),[.025,.975])
    print('weak packet',w.mean(),ci,(w>0).sum(),flush=True)
    for name in ['viking','fold']:
        ref=geology(name)
        if name=='fold':
            np.testing.assert_allclose(ref,np.load(OUT/'fold_ar.npz')['reference'],atol=1e-10)
        else:
            full=np.fft.rfft(ref[350:]*np.hanning(151)[:,None],axis=0)
            print('Viking HF fraction',norm(spectrum(ref))/norm(full),flush=True)
    for name in ['control','marmousi']:
        d=load_case(name)
        ref=d['reference']
        assert fidelity(ref,ref)['phase_deg']<1e-8
        assert abs(fidelity(ref,-ref)['phase_deg']-180)<1e-8
        reg=(*edge_masks(d),*weak_areas(d))
        for key,z in [('T10',invert(load10(91,'mixed'),torch.Tensor(d['observed']),(50.,50.))[0].numpy()),
                      ('T93',infer93(d['observed'],50.,50.,91))]:
            orig=next(r for r in read('standard') if r['section']==name and r['model']==key and int(float(r['seed']))==91)
            result=score_one(name,d,91,key,z,reg)
            for k in ('hf_db','weak_db','all_db','phase_deg'):
                assert abs(result[k]-float(orig[k]))<.01,(name,key,k,result[k],orig[k])
            print(name,key,'ok',flush=True)
if __name__=='__main__':check()
