from run import *
@t.no_grad()
def check():
    D=np.load(here/'priors.npz');R=tensor(np.stack([D[m] for m in ['I','Lag','Full']]))
    rows=list(csv.DictReader(open(base/'results.csv')))
    trace=[]
    for tag,y,_,_,db in data():
        n=1/(1+10**(db/10));obs=tensor(y);obs/=obs.square().mean().sqrt()
        def val(q,w):
            H=op(q)@W(30)
            c=H@((tensor(w)[:,None,None]*R).sum(0))@H.T
            c*=(1-n)/c.diagonal().mean();c.diagonal().add_(n)
            L=t.linalg.cholesky(c)
            return float(2*L.diagonal().log().mean()+t.linalg.solve_triangular(L,obs,upper=False).square().mean())
        for r in rows:
            if r['case']!=tag or not r['model'].startswith('Auto'):continue
            q=float(r['Q']);w=np.array([float(r[k]) for k in ['I','Lag','Full']])
            test=[val(np.clip(q*s,20,150),w) for s in [.999,1.001]]
            test.extend(val(q,.999*w+.001*z) for z in np.eye(3)[:2 if r['model']=='AutoLag' else 3])
            trace.append(dict(case=tag,model=r['model'],gain=float(r['nll'])-min(test)))
    write(base/'check.csv',trace)
    print(sorted(trace,key=lambda r:-r['gain'])[:4])
if __name__=='__main__':check()
