from refine import *
from scipy.signal import lfilter
import csv,time


def generate(seed,nx=10):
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
    u=(np.pi*rng.uniform(23,39)*DT*np.arange(-32,33))**2
    wave=(1-2*u)*np.exp(-u)
    t=torch.Tensor(np.stack([np.convolve(v,wave,'same') for v in ref.T],1))
    q=[(40,40),(50,50),(60,60),(70,70),(70,40),(40,65)][rng.integers(6)]
    clean=inverse(n,*q)[0]@t
    rho=rng.choice([0.,0.,0.,.55,.85])
    noise=torch.Tensor(lfilter([1],[1,-rho],rng.normal(size=ref.shape),axis=0))
    y=clean+noise*(clean.norm()/noise.norm())*10**(-rng.uniform(10,24)/20)
    return y/y.std(),t/y.std(),q


def example(nets,i):
    y,t,q=generate(i)
    inp=prepare93(nets,y,q)
    signal=power(band(t))
    error=power(inp[1]-band(t))
    # Soft reliability target uses the clean waveform only in training.
    rel=signal/(signal+error+.003)
    weight=(.18+power(t).sqrt()).reciprocal().clamp(.25,4.)
    return inp,t,rel,weight


def loss(model,sample,training=True):
    inp,target,oracle,w=sample
    pred,r,g=model(inp)
    e=pred-target
    time_weight=ramp(len(target))
    score=(time_weight*w*(e.square()+1.35*band(e).square())).mean()
    score+=.15*(time_weight*torch.diff(e,dim=1).square()).mean()
    if training and model.mode!='fixed':
        score+=.13*(time_weight*(r-oracle).square()).mean()
    return score


def train(seed,steps=1600):
    torch.set_num_threads(1)
    nets=upstream(seed)
    models={}
    opts={}
    sched={}
    for m in VARIANTS:
        torch.manual_seed(seed)
        models[m]=Calibrator(m)
        opts[m]=torch.optim.AdamW(models[m].parameters(),lr=.002,weight_decay=.001)
        sched[m]=torch.optim.lr_scheduler.CosineAnnealingLR(opts[m],steps,eta_min=.00012)
    val=[example(nets,15000000+i) for i in range(18)]
    best={m:float('inf') for m in VARIANTS}
    start=time.monotonic()
    with (ROOT/f'curve_{seed}.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['step','seconds',*VARIANTS])
        for i in range(1,steps+1):
            sample=example(nets,16000000+seed*10000+i)
            for m,model in models.items():
                opts[m].zero_grad(set_to_none=True)
                l=loss(model,sample)
                l.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                opts[m].step()
                sched[m].step()
            if i in (1,25,steps) or i%200==0:
                row=[i,round(time.monotonic()-start,1)]
                with torch.no_grad():
                    for m,model in models.items():
                        v=float(np.mean([loss(model,s,False).item() for s in val]))
                        if v<best[m]:
                            best[m]=v
                            torch.save(dict(seed=seed,mode=m,step=i,weights=model.state_dict()),ROOT/f'{m}_{seed}.pt')
                        row.append(round(v,6))
                w.writerow(row)
                f.flush()
                print(row,flush=True)


if __name__=='__main__':
    train(int(sys.argv[1]))
