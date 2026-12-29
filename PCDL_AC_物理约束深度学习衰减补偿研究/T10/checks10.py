from fit10 import generate
from joint import *
import csv


def check():
    torch.manual_seed(884)
    torch.set_num_threads(1)
    x=torch.randn(137,13,dtype=torch.double)
    rho=torch.tensor(.78,dtype=torch.double)
    torch.testing.assert_close(whiten(x,rho).square().sum(),(x*precision(x,rho)).sum())
    a=inverse(137,70,40)[0].double()
    y=torch.randn_like(x)
    torch.testing.assert_close(((a@x)*y).sum(),(x*(a.T@y)).sum())
    print('whitening precision and forward adjoint passed',flush=True)
    obs,target,q,_,_=generate(81092012)
    net=Inversion(91).train()
    obs.requires_grad_(True)
    pred,_=net(obs,q)
    loss=(pred-target).square().mean()
    loss.backward()
    assert torch.isfinite(obs.grad).all() and obs.grad.norm()>0
    assert torch.isfinite(net.steps.grad).all() and net.steps.grad.abs().min()>0
    rows=[]
    for k,m in [('encoder',net.encoder),('ssm',net.encoder.ssm),('complex_mask',net.dual.tf),
                ('temporal',net.dual.temporal),('edge',net.edge),('dip',net.dip),
                ('noise',net.noise),('gates',net.gates)]:
        v=list(m.parameters())
        assert all(t.requires_grad and t.grad is not None and torch.isfinite(t.grad).all() for t in v)
        norm=torch.sqrt(sum(t.grad.square().sum() for t in v)).item()
        assert norm>0,k
        rows.append([k,sum(t.numel() for t in v),norm])
    rows.append(['physical_steps',2,net.steps.grad.norm().item()])
    print('output-only backward',rows,'count',sum(p.numel() for p in net.parameters()),flush=True)
    with (ROOT/'gradients.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['block','parameters','output_mse_gradient_norm'])
        w.writerows(rows)
    with torch.no_grad():
        net.eval()
        obs=torch.randn(173,91)
        p,_=net(obs,q)
        z,_=tiled(net,obs,q,width=36)
        print('tile difference',float((p-z).abs().max()))
        torch.testing.assert_close(p,z,rtol=2e-4,atol=1.e-4)
        u,_,_=invert(net,obs,q)
        v,_,_=invert(net,-obs.flip(1),q)
        torch.testing.assert_close(u,-v.flip(1),atol=1.e-4,rtol=2.e-4)
        print('shape, horizontal tiling and two-view symmetry passed')


if __name__=='__main__':
    check()
