from common import *
@t.no_grad()
def bank(seed,nb=32):
    # Each section has 24 independent reflectivity sequences with a shared random depth envelope.
    t.manual_seed(seed)
    rows=[]
    B=12
    def uniform(a,b):return a+(b-a)*t.rand(B,device=dev,dtype=t.double)
    for chunk in range(nb):
        q=uniform(25,115);true=100/q
        f=uniform(24,38);db=uniform(9,21)
        frac=1/(1+10**(db/10))
        a=t.randn(B,N,24,device=dev,dtype=t.double)
        prob=uniform(.025,.45)
        a*=(t.rand_like(a)<prob[:,None,None])
        env=nn.functional.interpolate(t.randn(B,1,7,device=dev,dtype=t.double),size=N,mode='linear',align_corners=True)
        a*=t.exp(.5*env.transpose(1,2))
        ref=wmat(f)@a
        y=mat(true)@ref
        n=t.randn_like(y)
        y+=n*(power(y)/power(n)*10**(-db/10)).sqrt()[:,None,None]
        y/=power(y).sqrt()[:,None,None]
        # Random errors sample starts on both sides of the true Q.
        b=b0=100/(q*uniform(.72,1.28)).clamp(20,150)
        x=y
        for k in [5,10,15,20,25]:
            start=x;A=mat(b)
            for _ in range(5):x=x-.95*A.mT@(A@x-y)
            J=(mat(b+1e-5)-mat(b-1e-5))/2e-5
            z,d,gate=features(y,x,start,b,b0,A,J,k,frac,f)
            rows.append(t.cat([z,t.stack([b,d*gate,true],1)],1).float())
            # Mixed trajectories avoid training only on fully frozen or fully free runs.
            b=(b+uniform(0,1)*gate*d).clamp(100/150,5)
    return t.cat(rows)
def train():
    x=bank(61401);val=bank(61402,8)
    report=[]
    for seed in [73,74,75]:
        t.manual_seed(seed)
        model=Gain().to(dev)
        model.mu.copy_(x[:,:13].mean(0));model.sd.copy_(x[:,:13].std(0).clamp_min(1e-6))
        opt=t.optim.AdamW(model.parameters(),lr=.003)
        for ep in range(65):
            for batch in x[t.randperm(len(x),device=dev)].split(128):
                b,d,truth=batch[:,13:].T
                gain=model(batch[:,:13])
                loss=(((b+d*gain)/truth-1)**2).mean()
                opt.zero_grad();loss.backward();opt.step()
        with t.no_grad():
            b,d,truth=val[:,13:].T
            for label,m in [('freeze',0),('gate',1),('learned',model(val[:,:13]))]:
                err=((100/(b+m*d).clamp(100/150,5)-100/truth)**2).mean().sqrt()
                report.append(dict(seed=seed,method=label,validation_one_step_Q_RMSE=err.item()))
                print(report[-1])
        t.save(model.cpu().state_dict(),root/f'gain_{seed}.pt')
    write('validation.csv',report)
if __name__=='__main__':train()
