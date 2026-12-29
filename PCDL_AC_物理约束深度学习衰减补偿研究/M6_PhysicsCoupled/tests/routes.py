import sys
sys.path.insert(0,'scripts')
from train import *
t.manual_seed(155)
x=t.randn(2,8,64,32,device=dev)
for arch in ['M2','M4','M5-G','M5-L']:
    for arm in ['base','k3','wave','joint','stop','full','film']:
        t.manual_seed(66101)
        net=Net(arch,arm).cuda()
        o=net(x)
        if arm=='base': ref=o['d_hat'].detach()
        if arm=='film': t.testing.assert_close(o['d_hat'],ref,atol=0,rtol=0)
        head=net.net.head
        if arm=='film':head=head.head
        a,b=t.autograd.grad(o.get('phys',o['d_hat'].square().mean()),(head.q_head[-1].weight,head.wave_head[-1].weight),allow_unused=True)
        assert (a is not None and a.norm()>0)==(arm in ('k3','joint','full'))
        assert t.isfinite(b).all() and b.norm()>0
        print(arch,arm,None if a is None else a.norm().item(),b.norm().item())
for arch in ['M2','M4']:
    t.cuda.reset_peak_memory_stats()
    model=Net(arch,'full').cuda()
    x=t.randn(16,8,256,128,device=dev)
    o=model(x,amp=True)
    loss=o['d_hat'].square().mean()+o['phys']*.05
    loss.backward()
    assert all(t.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    print(arch,'AMP batch16',t.cuda.max_memory_allocated()/1e6,float(loss.detach()))
