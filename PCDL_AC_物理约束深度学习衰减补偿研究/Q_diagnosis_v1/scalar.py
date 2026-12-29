import torch as t, numpy as np, csv
from pathlib import Path
import wang, frozen_score as sc
from functools import lru_cache
root=Path(__file__).resolve().parent
sc.ROOT=root.parent/'Section_v1'
t.set_num_threads(3)
t.backends.cuda.matmul.allow_tf32=False
dev='cuda' if t.cuda.is_available() else 'cpu'
def save(file,rows):
    with open(root/file,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def load(name):
    d=sc.load_case(name)
    assert np.array_equal(d['observed'],np.load(sc.ROOT/name/'observed.npy'))
    assert float(d['q'])==50 and float(d['dt_s'])==.002
    return [t.tensor(d[k],device=dev,dtype=t.double) for k in ('reference','observed','attenuated')]
def A(beta):
    return wang.explicit_matrix(t.full((501,1),100/beta,dtype=t.double,device=dev),dt=.002)[0]
def dot(a,b):return (a*b).sum().item()
def snr(x,ref):
    return 20*np.log10(ref.norm().item()/(x-ref).norm().item()) if not t.equal(x,ref) else ''
def qstep(x,b,y):
    # Central-difference Jacobian in beta, scalar Gauss-Newton, bounded backtracking.
    r=A(b)@x-y
    h=1e-5
    j=((A(b+h)-A(b-h))/(2*h))@x
    g=dot(j,r)
    db=np.clip(-g/dot(j,j),-.25*b,.25*b)
    for i in range(16):
        c=float(np.clip(b+db*2**(-i),.5,10))
        s=A(c)@x-y
        if dot(s,s)<=dot(r,r):return c,g/dot(y,y)
    return b,g/dot(y,y)
@lru_cache(maxsize=10)
def step(b):
    return 1/float(t.linalg.matrix_norm(A(b).cpu(),2))**2
def test(case):
    ref,noisy,clean=load(case)
    print(case,'forward error',float((A(2)@ref-clean).norm()/clean.norm()),'step50',step(2))
    results=[];scores=[]
    for obs,y in [('15dB',noisy),('clean',clean)]:
        for method,initials in [('trueX',[55,45]),('fixed',[50,55,45]),('joint1',[55,45,50]),('joint5',[55,45,50]),('joint30',[55,45,50])]:
            for q0 in initials:
                b=100/q0;x=ref if method=='trueX' else y
                def log(k,phase,g=''):
                    s=snr(x,ref);r=(A(b)@x-y).norm().item()/y.norm().item()
                    results.append(dict(case=case,obs=obs,method=method,q0=q0,k=k,phase=phase,Q=100/b,Q_error=abs(100/b-50),SNR=s,relative_residual=r,grad_beta_before=g))
                log(0,'start')
                if method=='trueX':
                    for k in range(1,7):
                        b,g=qstep(x,b,y);log(k,'Q',g)
                else:
                    n=int(method[5:]) if method.startswith('joint') else 0
                    for k in range(1,31):
                        op=A(b)
                        x=x-step(b)*(op.T@(op@x-y))
                        log(k,'X')
                        if n and k%n==0:
                            b,g=qstep(x,b,y);log(k,'Q',g)
                    if obs=='15dB':
                        arr=x.cpu().numpy()
                        np.save(root/f'{case}_{method}_{q0}.npy',arr)
                        for region,s,c,norm in sc.assess(sc.load_case(case),arr):
                            scores.append(dict(case=case,method=method,q0=q0,region=region,SNR=s,corr=c,norm=norm))
                print(obs,method,q0,round(100/b,4),results[-1]['SNR'],round(results[-1]['relative_residual'],5))
    return results,scores
if __name__=='__main__':
    a,b=test('control');c,d=test('marmousi')
    save('paths.csv',a+c);save('regions.csv',b+d)
