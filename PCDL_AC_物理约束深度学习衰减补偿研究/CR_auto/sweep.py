import run as r
from run import *
@t.no_grad()
def main():
    r.W30=W(30)
    prior=np.load(here/'priors.npz')
    C=[tensor(prior[m]) for m in ['I','Lag','Full']]
    d=np.load(base.parent/'Section_v1/marmousi/section.npz')
    ref=tensor(d['reference']);n=tensor(d['noise']);rows=[]
    for q in [25,35,50,75,110]:
        clean=op(q)@ref
        y=clean+n*(clean.norm()/n.norm()*10**(-15/20))
        if q==50:assert float((y-tensor(d['observed'])).norm()/y.norm())<1e-7
        res=infer(y,15,C)
        res.extend([dict(model='Full',Q=fit(y,15,r.W30@t.linalg.cholesky(C[2]))),dict(model='Known',Q=q)])
        for item in res:
            v=item['Q'];z=solve(y,v,15)
            snr=float(20*t.log10(ref.norm()/(z-ref).norm()))
            rows.append(dict(true=q,**item,mae=abs(v-q),SNR=snr))
            np.save(base/'out'/f"sweep{q}_{item['model']}.npy",z.cpu().numpy())
        print(q,flush=True)
    write(base/'sweep.csv',rows)
if __name__=='__main__':main()
