import sys,json
sys.path[:0]=['original','scripts']
from wang import *
import physics_jointq as p
import numpy as np
from unittest.mock import patch
cfg=json.load(open('config/frozen.json'))['numerics']
t.manual_seed(cfg['seed'])
t.set_num_threads(3)
rows=[]
def check(name,a,b,key='fp64'):
    err=(a-b).norm().item()
    rel=err/max(b.norm().item(),1e-30)
    ok=rel<=cfg[key] or err<=cfg['absolute32' if key=='fp32' else 'absolute64']
    rows.append([name,key,err,rel,ok])
    if not ok: print(rows[-1],flush=True)
for i,name in enumerate(['constant','layers','random','chimney','low','high','infinite','offset','odd']):
    n=[64,76,256,128,96,120,65,100,47][i]
    dt=[.004,.002,.003][i%3]
    ref=[125.,200.,80.][i%3]
    off=.12 if i==7 else 0.
    kw=dict(dt=dt,f_ref=ref,t_offset=off,nfft=111 if i==8 else None)
    q=20+130*t.rand(2,n,7,dtype=t.double)
    d=t.randn_like(q)
    if i==0:q.fill_(60)
    if i==1:q[:,:38]=38;q[:,38:]=90
    if i==3:q.fill_(100);q[:,40:70,2:5]=22
    if i in (4,5):
        a=(t.arange(n,dtype=t.double)-n//2)*dt*math.pi*(12 if i==4 else 85)
        d[:]=((1-2*a*a)*(-a*a).exp())[:,None]
    if i==6:q.fill_(float('inf'))
    with patch('torch.cuda.is_available',return_value=False):
        refy=t.from_numpy(np.stack([p.apply_wang_2d(a.numpy(),b.numpy(),**kw) for a,b in zip(d,q)]))
    A=explicit_matrix(q,**kw)
    check(name+'-matrix',restore((A@flat(d).unsqueeze(-1)).squeeze(-1),d.shape),refy)
    check(name+'-npMatrix',A[0],t.tensor(p.build_attenuation_matrix(n,dt,q[0,:,0].numpy(),ref,off,kw['nfft'])))
    y=t.randn_like(d)
    f=forward_operator(d,q,chunk=3,**kw)
    check(name,f,refy)
    if i==6: check('identity',f,d)
    check(name+'-dot',(f*y).sum(),(d*adjoint_operator(y,q,**kw)).sum())
    for ty,key in [(t.double,'fp64'),(t.float,'fp32')]:
        check(name+'-cpu',forward_operator(d.to(ty),q.to(ty),**kw).double(),refy,key)
        if t.cuda.is_available():
            for op in [forward_operator,adjoint_operator]:
                check(name+'-gpu-'+op.__name__,op(d.cuda().to(ty),q.cuda().to(ty),**kw).cpu().double(),op(d,q,**kw),key)
    assert operator_norm_bound(q,**kw)+1e-10>=t.linalg.matrix_norm(A[0],2)**2
q=(30+80*t.rand(1,8,2,dtype=t.double)).requires_grad_()
d=t.randn_like(q,requires_grad=True)
y=t.randn_like(d)
def loss(d,q):return (forward_operator(d,q)*y).sum()
for k,g in enumerate(t.autograd.grad(loss(d,q),(d,q))):
    u=t.randn_like(g)
    a,b=(u,0) if k==0 else (0,u)
    eps=1e-4
    check(['d','Q'][k],(loss(d+eps*a,q+eps*b)-loss(d-eps*a,q-eps*b))/(2*eps),(g*u).sum(),'grad')
for op in (forward_operator,adjoint_operator,lambda d,q:solve(d,q,y,t.zeros(3,dtype=t.double))):
    assert t.autograd.gradcheck(op,(d,q),atol=1e-6,rtol=1e-4)
z=d.clone();z[:,:3]=0
check('history',forward_operator(z[:,3:],q[:,3:],history=q[:,:3],t_offset=.012),forward_operator(z,q)[:,3:])
check('tstar',cumulative_tstar(q[:,3:],history=q[:,:3],t_offset=.012),cumulative_tstar(q)[:,3:])
result=dict(rows=rows,cuda=t.cuda.is_available(),gradcheck=3,passed=all(r[-1] for r in rows) and t.cuda.is_available())
json.dump(result,open('results/numerics.json','w'),indent=1)
print(len(rows),result['passed'],[(k,max(r[3] for r in rows if r[1]==k)) for k in ['fp64','fp32','grad']])
assert result['passed']
