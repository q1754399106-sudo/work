from pathlib import Path
import sys
base=Path(__file__).resolve().parent
sys.path.insert(0,str(base.parent/'CR_v1'))
from experiment import *
from scipy.optimize import minimize
def infer(y,db,C):
    n=1/(1+10**(db/10))
    obs=y/y.square().mean().sqrt()
    def loss(v):
        logq,l,f=v
        h=op(float(np.exp(logq)))@W30
        R=(1-f)*((1-l)*C[0]+l*C[1])+f*C[2]
        c=h@R@h.T
        c*=(1-n)/c.diagonal().mean()
        c.diagonal().add_(n)
        L=t.linalg.cholesky(c)
        z=t.linalg.solve_triangular(L,obs,upper=False)
        return float(2*L.diagonal().log().mean()+z.square().mean())
    q0=fit(y,db,W30)
    def opt(v,free):
        fit1=minimize(loss,v,method='L-BFGS-B',bounds=[np.log([20,150]),(0,1),(0,int(free))],options=dict(eps=1e-5,ftol=1e-11,gtol=1e-7,maxiter=40))
        if not fit1.success:print(fit1.message,flush=True)
        return fit1
    a=opt([np.log(q0),.5,0],False)
    b=opt([a.x[0],a.x[1],.25],True)
    out=[]
    for m,v in [('I',[np.log(q0),0,0]),('AutoLag',a.x),('AutoFull',min([a,b],key=lambda z:z.fun).x)]:
        u,l,f=v
        out.append(dict(model=m,Q=np.exp(u),I=(1-l)*(1-f),Lag=l*(1-f),Full=f,nll=loss(v)))
    return out
def data():
    for tag in [*cases,*sorted(z.stem for z in (p/'data').glob('*.npz'))]:
        yield tag,*load(tag)
    d=np.load(base.parent/'Section_v1/marmousi/section.npz')
    y=d['attenuated'];rng=np.random.default_rng(873021)
    for i in range(10):
        n=rng.normal(size=y.shape)
        yield 'rep'+str(i),y+n*(np.linalg.norm(y)/np.linalg.norm(n)*10**(-15/20)),d['reference'],50,15
@t.no_grad()
def main():
    global W30
    W30=W(30)
    priors=np.load(here/'priors.npz')
    C=[tensor(priors[m]) for m in ['I','Lag','Full']]
    old={(r['case'],r['model']):r for r in csv.DictReader(open(here/'scores.csv')) if r['f']=='30'}
    rows=[]
    for tag,y,x,q,db in data():
        y=tensor(y)
        results=infer(y,db,C)
        if (tag,'I') in old:
            assert abs(results[0]['Q']-float(old[tag,'I']['Q']))<1e-4
            for m in ['Lag','Full']:
                results.append(dict(model=m,Q=float(old[tag,m]['Q'])))
        results.append(dict(model='Known',Q=q))
        ref=tensor(x);B=eval_tf(ref)
        for r in results:
            u=r['Q'];z=solve(y,u,db);Z=eval_tf(z)
            def snr(j):return float(20*t.log10(ref[j:].norm()/(z-ref)[j:].norm()))
            ph=float((t.angle(Z*B.conj()).abs()*B.abs().square()).sum()/B.abs().square().sum())*180/np.pi
            rows.append(dict(case=tag,**r,true=q,bias=u-q,mae=abs(u-q),SNR=snr(0),deep=snr(350),phase=ph))
            if (tag,r['model']) in old:assert abs(snr(0)-float(old[tag,r['model']]['SNR']))<1e-5
            np.save(base/'out'/f"{tag}_{r['model']}.npy",z.cpu().numpy())
        write(base/'results.csv',rows)
        print(tag,[(round(float(v['Q']),3),round(float(v.get('Full',0)),3)) for v in results[:3]],flush=True)
if __name__=='__main__':main()
