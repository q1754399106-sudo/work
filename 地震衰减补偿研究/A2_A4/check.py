from run import *
t.manual_seed(3)
d=np.load(data/'pilot.npz')
b=t.tensor(d['beta_true'][0,:,:3],dtype=t.float64,requires_grad=True)
x=t.tensor(d['D_sta'][0,:,:3],dtype=t.float64,requires_grad=True)
y=t.tensor(d['D_obs'][0,:,:3],dtype=t.float64)
def pred(x,b):
    return wang.restore((wang.explicit_matrix(100/b)@wang.flat(x).unsqueeze(-1)).squeeze(-1),x.shape)
def obj(x,b):return .5*(pred(x,b)-y).square().sum()
clean=t.tensor(d['D_clean_att'][0,:,:3])
print('relative clean mismatch',float(((pred(x,b)-clean).norm()/clean.norm()).detach()))
gx,gb=t.autograd.grad(obj(x,b),(x,b))
for j,g in enumerate((gx,gb)):
    v=t.randn_like(g)
    def f(h):return obj(x+h*v,b) if j==0 else obj(x,b+h*v)
    fd=(f(1e-5)-f(-1e-5))/2e-5
    err=float(((fd-(v*g).sum())/fd).detach().abs())
    print('directional gradient relative error',j,err)
    assert err<1e-6
