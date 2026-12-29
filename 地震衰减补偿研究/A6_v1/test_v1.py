from common import *
from init_q import estimate
import frozen_score as sc
from functools import lru_cache
sc.ROOT=root.parent/'Section_v1'
@lru_cache(maxsize=120)
def norm_step(b):
    op=mat(t.tensor([b],dtype=t.double))[0]
    return 1/float(t.linalg.matrix_norm(op,2))**2
@t.no_grad()
def run(y,q,mode,seed,frequency=30,db=15):
    def scalar(v):return t.tensor([float(v)],device=dev,dtype=t.double)
    b=b0=scalar(100/q)
    x=y;history=[]
    if mode=='A6.3':
        net=Gain()
        net.load_state_dict(t.load(root/f'gain_{seed}.pt',map_location='cpu',weights_only=True))
        net.to(dev).eval()
    def record(k,dbeta=0.,confidence=0.,gain=0.,change=0.,accepted=0.):
        r=mat(b)@x-y
        history.append((dict(k=k,Q=float(100/b),GN_delta_beta=float(dbeta),confidence=float(confidence),
                      multiplier=float(gain),relative_X_change=float(change),applied_delta_beta=float(accepted),
                      residual=float((power(r)/power(y)).sqrt())),x[0].cpu().numpy()))
    record(0)
    for k in range(5,31,5):
        op=mat(b);step=norm_step(float(b))
        start=x
        for _ in range(5):x=x-step*op.mT@(op@x-y)
        if k==30 or mode in ('A6.1','fixed55','known50'):
            record(k);continue
        J=(mat(b+1e-5)-mat(b-1e-5))/2e-5
        z,d,confidence=features(y,x,start,b,b0,op,J,k,scalar(1/(1+10**(db/10))),scalar(frequency))
        if mode=='raw':confidence=t.ones_like(confidence)
        gain=net(z.float()).double() if mode=='A6.3' else t.ones_like(b)
        before=power(op@x-y)
        old=b
        for n in range(16):
            candidate=(b+gain*confidence*d*2**(-n)).clamp(100/150,5)
            if power(mat(candidate)@x-y)<=before:
                b=candidate;break
        record(k,d,confidence,gain,z[0,4],b-old)
    return history
def test(case):
    y=t.tensor(np.load(sc.ROOT/case/'observed.npy'),dtype=t.double,device=dev)
    assert y.shape==(501,481)
    q0,_=estimate(y,30,15)
    y=y[None]
    print(case,'initial Q',q0)
    traces={}
    for name in ['fixed55','known50','A6.1','raw','A6.2','A6.3']:
        for seed in ([73,74,75] if name=='A6.3' else [0]):
            q={'fixed55':55,'known50':50}.get(name,q0)
            h=run(y,q,name,seed)
            traces[name,seed]=h
            np.save(root/f'{case}_{name}_{seed}.npy',h[-1][1])
    d=sc.load_case(case)
    assert np.array_equal(d['observed'],y[0].cpu().numpy())
    rows=[];scores=[]
    for (name,seed),h in traces.items():
        for u,z in h:
            s=20*np.log10(np.linalg.norm(d['reference'])/np.linalg.norm(d['reference']-z))
            rows.append(dict(case=case,model=name,seed=seed,**u,Q_abs_error=abs(u['Q']-float(d['q'])),snr=s))
        for reg,s,c,a in sc.assess(d,z):
            scores.append(dict(case=case,model=name,seed=seed,region=reg,SNR=s,correlation=c,norm=a))
        print(name,seed,round(rows[-1]['Q'],5),round(rows[-1]['snr'],6))
    return rows,scores
if __name__=='__main__':
    a,b=test('control');c,d=test('marmousi')
    write('paths.csv',a+c);write('regions.csv',b+d)
