from cal import *
torch.manual_seed(57)
op=Operator('KJ')
Y=tensor(np.random.default_rng(42).normal(size=(N,6)))
T=tensor(tw)
u=torch.tensor(.53,device=dev,requires_grad=True)
rho=torch.tensor(.12,device=dev,requires_grad=True)
d0=torch.randn_like(Y,requires_grad=True)
g=torch.randn_like(Y)
def f(u,rho,d):
    ctx=context(op,u,Y,T)
    z=d
    for _ in range(4):
        z=solve(z,rho,ctx,0,6)
    return (z*g).sum()
v=f(u,rho,d0)
v.backward()
results={}
with torch.no_grad():
    for name,a,step in [('u',u,.02),('rho',rho,.001),('d',d0,.01)]:
        direction=torch.ones_like(a) if a.ndim==0 else torch.randn_like(a)
        def val(t):
            args=[b if b is not a else b+t*direction for b in [u,rho,d0]]
            return f(*args).item()
        fd=(val(step)-val(-step))/(2*step)
        ad=(a.grad*direction).sum().item()
        results[name]=dict(diff=fd,autograd=ad,relative=abs(fd-ad)/max(abs(ad),1e-6))
    A,D=op.pair(tensor(0.))
    results['matrix']=np.linalg.norm(A.cpu().numpy()-matrix('KJ'))/np.linalg.norm(matrix('KJ'))
print(results)
save(Path('grad.json'),results)
