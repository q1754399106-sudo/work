"""Verify inputs, checkpoint selection, summary tables and inference invariants."""
from assess101 import *
from train101 import sample,objective
def verify():
    for s in SEEDS:
        for k in ['full','no_weak']:
            log=read(OUT/f'{k}_{s}.csv')
            assert [r['step'] for r in log]==[1,25,75,150,225,300,375,450]
            ck=torch.load(OUT/f'{k}_{s}.pt',weights_only=True,map_location='cpu')
            assert ck['step']==min(log,key=lambda r:r['validation'])['step']
            net=restore101(s,k)
            print(s,k,ck['step'],flush=True)
    net=restore101(91)
    print('parameters',sum(p.numel() for p in net.parameters()))
    chk=read(OUT/'scores.csv')
    assert len(chk)==42
    for m in ('control','marmousi','viking_white','viking_ar'):
        d=viking(m.endswith('_ar')) if m.startswith('viking') else load_case(m)
        reg=(*edge_masks(d),*weak_areas(d))
        for s in SEEDS:
            out=np.load(OUT/f'{m}_{s}.npy')
            row=score_one(m,d,s,'T101',out,reg)
            src=next(r for r in chk if r['section']==m and r['model']=='T101' and r['seed']==s)
            for k in ('all_db','hf_db','weak_db','hf_ratio','phase_deg'):
                assert abs(src[k]-row[k])<1.e-4
        print(m,'scores verified',flush=True)
    y=load_case('control')['observed']
    z,_=predict(net,y)
    assert np.max(abs(z-np.load(OUT/'control_91.npy')))<1.e-5
    z0,_=predict(net,np.zeros((501,8)))
    assert not np.any(z0)
    x=y[:,10:45]
    z1,_=predict(net,x)
    z2,_=predict(net,-x[:,::-1])
    np.testing.assert_allclose(z1,-z2[:,::-1],atol=1.e-5)
    for x in [y[:50],y[:,:1],np.full((501,8),np.nan)]:
        try:predict(net,x)
        except ValueError:continue
        raise AssertionError('Invalid input accepted')
    net.train()
    loss=objective(net,sample(76000124))
    loss.backward()
    for group in [net.core.encoder,net.core.dual,net.core.gates,net.mask]:
        assert sum(p.grad.abs().sum() for p in group.parameters() if p.grad is not None)>0
    print('Inference, gradient and checkpoint checks passed',flush=True)
if __name__=='__main__':verify()
