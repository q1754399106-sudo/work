"""Numerical checks for the custom state-space layer and inversion pipeline."""
from model import *
from train import sample


def check_scan():
    # Compare outputs and all five gradients against a literal recurrence.
    u = torch.randn(3,79,7,dtype=torch.double,requires_grad=True)
    d = torch.rand_like(u)*.15+.002
    b,c = (torch.randn(3,79,16,dtype=torch.double) for _ in range(2))
    rates = .01+torch.rand(7,16,dtype=torch.double)*6
    args = [v.requires_grad_() for v in (u,d,b,c,rates)]
    h = 0
    expected = []
    for i in range(u.shape[1]):
        dt = d[:,i,:,None]
        h = (-dt*rates).exp()*h+dt*u[:,i,:,None]*b[:,i,None,:]
        expected.append((h*c[:,i,None,:]).sum(-1))
    expected = torch.stack(expected,1)
    out = scan(*args)
    torch.testing.assert_close(out,expected,atol=1e-10,rtol=1e-9)
    a = torch.autograd.grad(out.square().mean(),args)
    b = torch.autograd.grad(expected.square().mean(),args)
    for actual,reference in zip(a,b):
        torch.testing.assert_close(actual,reference,atol=1e-10,rtol=1e-9)
    print('recurrence and gradients: OK')


def check_model():
    models = []
    for mode in ('physics','feature'):
        torch.manual_seed(14)
        net = T90(mode)
        models.append(net)
        (x,p),y = sample(837, n=259,nx=5)
        pred = net(x,p)
        assert pred.shape == y.shape
        (pred-y).square().mean().backward()
        for name,w in net.named_parameters():
            assert w.grad is not None and torch.isfinite(w.grad).all() and w.grad.abs().sum()>0, name
        for grad in net.ssm.condition[-1].weight.grad.chunk(3):
            assert grad.norm()>0
        shift = (net(x,torch.zeros_like(p))-pred).abs().max().item()
        assert (shift > 0) == (mode=='physics')
        net.eval()
        torch.testing.assert_close(compensate(net,x[0]*4,40,40),4*compensate(net,x[0],40,40))
        assert compensate(net,x[0],40,40).shape == x[0].shape
        z = torch.randn(5,67,128)
        ctx = torch.randn(5,67,6)
        torch.testing.assert_close(net.ssm(z,ctx),net.ssm(z.flip(1),ctx.flip(1)).flip(1))
        print(mode, 'condition perturbation max change:',shift)
    for v,w in zip(*[m.parameters() for m in models]):
        torch.testing.assert_close(v,w)
    print('matched weights, odd shapes, direction symmetry, conditioning and gradients: OK')


if __name__=='__main__':
    torch.manual_seed(91)
    torch.set_num_threads(1)
    check_scan()
    check_model()

