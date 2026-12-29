from fit import generate
from deep import *


def run():
    torch.manual_seed(14)
    torch.set_num_threads(1)
    y,t,q=generate(83,nx=8)
    x=features(load('physics',91),y,*q)
    net=Correction()
    torch.testing.assert_close(net(x),x[0],atol=0,rtol=0)
    torch.nn.init.normal_(net.tf.mask[-1].weight,std=.03)
    z=net(x)
    (z-t).square().mean().backward()
    for name,param in net.named_parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all(),name
    assert all(g.norm()>0 for g in net.tf.mask[-1].weight.grad)
    assert torch.equal(z[:150],x[0,:150])
    wide=x.repeat(1,1,8)
    with torch.no_grad():
        torch.testing.assert_close(predict(net,wide),net(wide),atol=.00002,rtol=.00002)
    for n in (64,128):
        win=torch.hann_window(n)
        stft=torch.stft(y.T,n,n//4,window=win,normalized=True,return_complex=True)
        decoded=torch.istft(stft,n,n//4,window=win,normalized=True,length=len(y))
        torch.testing.assert_close(decoded.T,y,atol=2e-6,rtol=2e-6)
    print('Both STFT round trips, identity, shallow guard, gradients and overlapping tiles passed')


if __name__=='__main__':
    run()

