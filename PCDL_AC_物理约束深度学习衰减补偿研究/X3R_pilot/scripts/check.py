from pilot import *
from strict import replace_padding
from trainers import set_deterministic_seed
set_deterministic_seed(1,torch.device('cpu'))
m=models.LateralLocalAttnPreserveV()
x=torch.randn(80,15,requires_grad=True)
p=torch.zeros_like(x)
c=torch.ones_like(x)
m.eval()
m.offset=0
a=m(x,p,c)
m.bias_map=torch.zeros(7,80,15)
assert torch.equal(m(x,p,c),a)
y=torch.ones_like(x)
y[:,8:]=-1
b=reliability(y,p)
assert b[3].eq(0).all() and b[4:,40,7].exp().max()<.101 and b[:3,40,7].exp().min()>.999
m.bias_map=b
assert torch.equal(m(x,p,0*c),x)
z=m(x,p,c)
assert torch.allclose(m.last_weights.sum(0),c,atol=1e-6)
z.square().mean().backward()
assert torch.isfinite(x.grad).all() and all(torch.isfinite(t.grad).all() for t in m.parameters())
print('PASS zero bias, step paths, self, zero coherence, normalization, gradients')
