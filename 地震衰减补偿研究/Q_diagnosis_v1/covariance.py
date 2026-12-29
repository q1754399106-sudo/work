from scalar import *
from scipy.optimize import minimize_scalar
def estimate(y,freq,noise_db):
    # Zero mean independent reflectivities, unknown overall variance set by observed power.
    device=y.device
    times=t.arange(501,device=device,dtype=t.float64)*.002
    a=(np.pi*freq*(times[:,None]-times[None,:]))**2
    W=(1-2*a)*t.exp(-a)
    frac=1/(1+10**(noise_db/10))
    scale=y.square().mean()
    def loss(q):
        H=A(100/q)@W
        C=H@H.T
        C=C*((1-frac)*scale/C.diagonal().mean())
        C.diagonal().add_(frac*scale)
        L=t.linalg.cholesky(C)
        z=t.linalg.solve_triangular(L,y,upper=False)
        return float(2*L.diagonal().log().mean()+z.square().mean())
    qs=np.arange(20,151,5)
    scores=[loss(float(q)) for q in qs]
    j=int(np.argmin(scores))
    fit=minimize_scalar(loss,bounds=(qs[max(0,j-1)],qs[min(len(qs)-1,j+1)]),method='bounded',options={'xatol':.001})
    return fit.x, list(zip(qs,scores))
if __name__=='__main__':
    rows=[];profiles=[]
    for case in ['control','marmousi']:
        y=t.tensor(np.load(sc.ROOT/case/'observed.npy'),device=dev,dtype=t.float64)
        preds=[]
        for f,db in [(30,15),(27,15),(33,15),(30,12),(30,18)]:
            q,profile=estimate(y,f,db)
            for candidate,value in profile:profiles.append(dict(case=case,f=f,db=db,Q=candidate,objective=value))
            b=100/q;op=A(b);x=y
            for k in range(30):x=x-step(b)*(op.T@(op@x-y))
            preds.append((f,db,q,x))
            if (f,db)==(30,15):np.save(root/f'{case}_covariance.npy',x.cpu().numpy())
        ref,obs,_=load(case)
        assert t.equal(obs,y)
        for f,db,q,x in preds:
            out=snr(x,ref)
            print(case,f,db,q,out)
            rows.append(dict(case=case,f_Hz=f,snr_assumed=db,Q=q,snr_out=out))
    save('covariance.csv',rows);save('profiles.csv',profiles)
