from train93 import generate,loss
from refine import *
from score93 import load_case


def run():
    torch.set_num_threads(1)
    for name in ['control','marmousi']:
        d=load_case(name)
        np.testing.assert_array_equal(d['observed'],np.load(ROOT.parent/'Section_v1'/name/'observed.npy'))
        assert np.allclose(d['observed'],d['attenuated']+d['noise'])
        print(name, d['observed'].shape)
    y,t,q=generate(40000011,12)
    x=prepare93(upstream(91),y,q)
    signal=power(band(t))
    oracle=signal/(signal+power(x[1]-band(t))+.003)
    for mode in VARIANTS:
        model=Calibrator(mode)
        pred,r,g=model(x)
        assert (r>=0).all() and (r<=1).all()
        assert (g>=.4).all() and (g<=1.51).all()
        assert torch.equal(pred[:150],x[0][:150])
        if mode=='fixed':
            assert torch.equal(pred,x[0])
        value=loss(model,(x,t,oracle,torch.ones_like(t)))
        value.backward()
        grad=model.layers[-1].weight.grad
        assert torch.isfinite(grad).all() and grad[:2].norm()>0
        if mode!='fixed':
            assert grad[2].norm()>0 and grad[3].norm()>0
        with torch.no_grad():
            model.layers[-1].weight.normal_(0,.1)
            altered=x[3].clone()
            altered[11:]+=1
            a=model(x)[0]
            b=model((*x[:3],altered))[0]
            assert torch.equal(a,b)==(mode=='single')
    z=torch.randn(501,8)
    for d in (z*0,z,z.flip(1)):
        c=directional(d,band(d),torch.zeros_like(d))
        assert all(torch.isfinite(v).all() for v in c)
    print('Checks passed: frozen inputs, gradients, gate bounds, shallow identity, ablation, finite values')


if __name__=='__main__':
    run()
