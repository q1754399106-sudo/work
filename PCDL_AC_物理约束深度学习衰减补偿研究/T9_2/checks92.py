from lateral import *


def run():
    torch.set_num_threads(1)
    torch.manual_seed(54)
    t=torch.arange(501)*DT
    test=torch.stack([torch.cos(2*torch.pi*f*t) for f in [12,52,100]],1)
    result=band(test)
    # Reflected finite windows have edge transients. Check the interior and endpoints separately.
    err=result-test*torch.tensor([0.,1.,0.])
    assert err[70:-70].abs().max()<.001
    assert err.abs().max()<.01
    a=torch.randn(501,6)
    b=torch.roll(a,2,0)
    d,w=shifts(a,b)
    assert abs(d[20:-20].median()-2)<.05
    assert w[20:-20].mean()>.90
    wrong=shifts(a,torch.randn_like(a))[1]
    assert wrong.mean()<.2
    stack=a[None].repeat(3,1,1)
    edges=[propagate(stack,side) for side in (-1,1)]
    assert edges[0][2][:,0].max()==0 and edges[1][2][:,-1].max()==0
    # Constant sections are invariant to both directions and missing neighbors.
    s=torch.ones_like(stack)
    for gate in (True,False):
        torch.testing.assert_close(aggregate(s,[propagate(s,j) for j in (-1,1)],gate),s)
    x=torch.randn(7,*a.shape)
    c=context(a,x,b)
    for m in MODES:
        net=Refiner(m)
        torch.testing.assert_close(net(c[m]),a)
        (net(c[m])-b).square().mean().backward()
        assert torch.isfinite(net.net[-1].weight.grad).all()
        if m!='broad':
            assert net.net[-1].weight.grad[1].norm()>0
    print('Band, lag, mismatch gate, edges, constant field, identity, gradients passed')


if __name__=='__main__':
    run()

