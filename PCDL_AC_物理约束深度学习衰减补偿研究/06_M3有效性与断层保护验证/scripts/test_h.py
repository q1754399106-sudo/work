from run_h import *
from strict import replace_padding
from models import T4UnrolledProxCombo, grad_single_band_lateral, dip_steered_lateral_loss, precompute_hqs_context
from copy import deepcopy

def test_design():
    assert len({r['run_id'] for r in ROWS})==420
    for i in range(0,420,3):
        block=ROWS[i:i+3]
        assert len({r['pair_id'] for r in block})==1
        assert [r['arm'] for r in block]==['M0','M3','POST4']

def test_padding():
    torch.manual_seed(42)
    for mod,shape in [(torch.nn.Conv1d(1,3,3,padding=2,padding_mode='reflect'),(2,1,14)),
                      (torch.nn.Conv2d(2,1,3,padding=2,padding_mode='reflect'),(2,2,15,13))]:
        mod=mod.double()
        other=deepcopy(mod)
        replace_padding(other)
        x=torch.randn(shape,dtype=torch.double,requires_grad=True)
        a,b=mod(x),other(x)
        assert torch.allclose(a,b,atol=1e-8,rtol=0)
        ga,gb=[torch.autograd.grad(v.square().sum(),x)[0] for v in (a,b)]
        assert torch.allclose(ga,gb,atol=1e-8,rtol=0)

def test_gradient():
    torch.manual_seed(11)
    u=torch.randn(30,12,dtype=torch.double,requires_grad=True)
    c=torch.rand_like(u)
    p=torch.randn_like(u)
    expected=torch.autograd.grad(11*dip_steered_lateral_loss(u,p,c),u)[0]
    actual=grad_single_band_lateral(u,p,c[:,:-1]**2)
    assert torch.max(abs(actual-expected))<1e-7

def test_zero():
    torch.manual_seed(32)
    net=T4UnrolledProxCombo('X1_CNN_NoLN')
    replace_padding(net)
    x=torch.randn(50,16)
    p=torch.randn_like(x)
    c=torch.rand_like(x)
    ctx=precompute_hqs_context(x.numpy(),np.ones(50),np.eye(50))
    for place in ['none','interleaved','post']:
        cfg=None if place=='none' else dict(placement=place,eta_max=0,w=c[:,:-1]**2)
        net.zero_grad()
        y=net(x,p,c,hqs_ctx=ctx,stage_lat_cfg=cfg)
        y.square().mean().backward()
        g=torch.cat([q.grad.flatten() for q in net.parameters() if q.grad is not None])
        if place=='none': ref=y.detach(),g
        else: assert torch.equal(y,ref[0]) and torch.equal(g,ref[1])

def test_fault():
    d=make_step_fault_benchmark()
    x=d['D_sta']
    m=fault_scores(x,d)
    assert m['E_both']==0 and m['throw_abs_err_ms']<=1 and m['E_far']==0
    a=x.copy()
    a[330,110]+=.6
    assert fault_scores(a,d)['E_both']>0
    a=x.copy()
    a[:,111:]=np.roll(a[:,111:],2,axis=0)
    assert 1.5<=fault_scores(a,d)['throw_abs_err_ms']<=2.5
    d=make_step_fault_benchmark(throw_ms=0)
    assert fault_scores(d['D_sta'],d)['E_both'] is None
