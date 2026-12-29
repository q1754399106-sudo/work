from joint import *
from scipy.signal import lfilter
import csv,time


def generate(seed,nx=8):
    rng=np.random.default_rng(seed)
    n=501
    x=np.arange(nx)-nx/2
    fault=rng.integers(2,nx-1)
    shift=(np.arange(nx)>=fault)*rng.choice([-1,1])*rng.uniform(6,24) if rng.random()<.48 else 0
    dense=rng.random()<.70
    count=rng.integers(42,145) if dense else rng.integers(10,26)
    slope=rng.uniform(-3.6,3.6) if dense else rng.uniform(-.55,.55)
    pos=rng.uniform(2,n-2,(count,1))
    pos=pos+shift+(slope+rng.uniform(-.5,.5,(count,1)))*x+rng.uniform(-.06,.06)*x*x
    amp=rng.normal(size=(count,1))*(1+rng.uniform(-.06,.06,(count,1))*x)
    if dense:
        # Heterogeneous reflectivity with quiet intervals, terminations and weak packets.
        amp*=rng.choice([.12,.35,1.,2.],size=(count,1),p=[.22,.25,.41,.12])
        amp*=np.where(np.sin(.036*pos+rng.uniform(0,6))<-.45,.24,1.)
        amp*=np.where((rng.random((count,1))<.1)&(x>0),0.,1.)
    else:
        amp=np.sign(amp)*np.clip(abs(amp),.35,1.2)
    ref=np.zeros((n,nx))
    ix=np.broadcast_to(np.arange(nx),pos.shape)
    for j in (0,1):
        k=np.floor(pos).astype(int)+j
        good=(k>=0)&(k<n)
        np.add.at(ref,(k[good],ix[good]),(amp*(1-abs(pos-k)))[good])
    u=(np.pi*rng.uniform(25,36)*DT*np.arange(-32,33))**2
    wave=(1-2*u)*np.exp(-u)
    t=torch.Tensor(np.stack([np.convolve(v,wave,'same') for v in ref.T],1))
    q=[(40,40),(50,50),(60,60),(70,70),(70,40),(40,65)][rng.integers(6)]
    clean=inverse(n,*q)[0]@t
    rho=rng.choice([0.,0.,0.,.55,.85])
    noise=torch.Tensor(lfilter([1],[1,-rho],rng.normal(size=ref.shape),axis=0))
    y=clean+noise*(clean.norm()/noise.norm())*10**(-rng.uniform(11,22)/20)
    return y/y.std(),t/y.std(),q,torch.tensor(float(rho)),(y-clean).std()/y.std()



def objective(net,sample,variant='joint',validate=False):
    y,t,q,rho,sigma=sample
    pred,(s,r,rel,prior,high)=net(y,q)
    err=pred-t
    a=inverse(len(y),*q)[0]
    # An amplitude-sensitive weak-event prior plus the wavelet-domain physical error.
    energy=power(t).add(.001).sqrt()
    weak=(.35+energy).reciprocal().clamp(.25,2.5)
    depth=.6+ramp(len(y))
    wt=depth*weak
    reference=band(t)
    hferr=band(err)
    if variant=='plain' and not validate:
        return err.square().mean()+.1*torch.diff(err,dim=1).square().mean()
    wave_loss=(wt*err.square()).mean()
    band_loss=(wt*hferr.square()).mean()
    slope_loss=(depth*torch.diff(err,dim=1).square()).mean()
    # In training only: enforce the noise-free observed response of weak reflectors.
    physical=whiten(a@pred-a@t,rho)
    phys_loss=(wt*(physical.square()+.15*wavelet(physical).square())).mean()
    main=wave_loss+1.15*band_loss+.15*slope_loss+.45*phys_loss
    if validate:
        return main
    # Calibrate noise parameters against known draws; no target enters inference.
    lab=power(reference)/(power(reference)+power(band(prior.detach())-reference)+.003)
    nloss=(s.log()-sigma.log()).square()+(rho-r).square()
    return main+.08*nloss+.065*(depth*(rel-lab).square()).mean()


def fit(seed,variant='joint',steps=1200):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    model=Inversion(seed).train()
    groups=[dict(params=model.encoder.parameters(),lr=2.5e-5),
            dict(params=model.dual.parameters(),lr=.00010),
            dict(params=list(model.edge.parameters())+list(model.dip.parameters()),lr=.0002),
            dict(params=[model.steps]+list(model.gates.parameters())+list(model.noise.parameters()),lr=.0018)]
    opt=torch.optim.AdamW(groups,weight_decay=.0003,foreach=True)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.000004)
    val=[generate(38000000+i) for i in range(14)]
    start=time.monotonic()
    best=float('inf')
    key=f'{variant}_{seed}'
    with (ROOT/(key+'.csv')).open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['step','seconds','train','validation'])
        for i in range(1,steps+1):
            sample=generate(40000000+seed*10000+i)
            opt.zero_grad(set_to_none=True)
            loss=objective(model,sample,variant)
            loss.backward()
            if i==1:
                assert all(p.grad is not None for p in model.parameters())
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            schedule.step()
            if i in (1,20,steps) or i%150==0:
                model.eval()
                with torch.no_grad():
                    v=np.mean([float(objective(model,item,validate=True)) for item in val])
                    if v<best:
                        best=v
                        torch.save(dict(weights=model.state_dict(),seed=seed,variant=variant,step=i),ROOT/(key+'.pt'))
                model.train()
                row=[i,round(time.monotonic()-start,1),round(loss.item(),6),round(float(v),6)]
                writer.writerow(row)
                f.flush()
                print(row,flush=True)


if __name__=='__main__':
    fit(int(sys.argv[1]),sys.argv[2])

