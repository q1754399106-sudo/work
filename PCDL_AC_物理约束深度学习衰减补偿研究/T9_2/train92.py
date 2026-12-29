from lateral import *
import csv
import time
from scipy.signal import lfilter


def generate(seed,n=501,nx=8):
    rng=np.random.default_rng(seed)
    x=np.arange(nx)
    fault=rng.integers(1,nx)
    shift=(x>=fault)*rng.choice([-1,1])*rng.integers(6,22) if rng.random()<.65 else 0
    slope=rng.uniform(-2.1,2.1) if rng.random()<.4 else rng.uniform(-.55,.55)
    ref=np.zeros((n,nx))
    dense=rng.random()<.55
    n_events=rng.integers(38,110) if dense else rng.integers(9,32)
    pos=rng.uniform(0,n,(n_events,1))+shift+(slope+rng.uniform(-.45,.45,(n_events,1)))*x
    amp=rng.normal(size=(n_events,1))*(1+x*rng.uniform(-.04,.04,(n_events,1)))
    amp*=np.exp(rng.uniform(-.85,.65)*pos/n)
    if not dense:
        amp=np.sign(amp)*np.clip(abs(amp),.35,1.2)
    ix=np.broadcast_to(x,pos.shape)
    for j in [0,1]:
        k=np.floor(pos).astype(int)+j
        good=(k>=0)&(k<n)
        np.add.at(ref,(k[good],ix[good]),(amp*(1-abs(pos-k)))[good])
    u=(np.pi*rng.uniform(23,39)*DT*np.arange(-32,33))**2
    wave=(1-2*u)*np.exp(-u)
    truth=torch.Tensor(np.stack([np.convolve(v,wave,'same') for v in ref.T],1))
    q=[(40,40),(45,45),(50,50),(55,55),(60,60),(70,70),(70,40),(40,65)][rng.integers(8)]
    clean=inverse(n,*q)[0]@truth
    rho=rng.choice([0.,0.,0.,.55,.85])
    noise=torch.Tensor(lfilter([1],[1,-rho],rng.normal(size=ref.shape),axis=0))
    y=clean+noise*(clean.norm()/noise.norm())*10**(-rng.uniform(11,24)/20)
    scale=y.std()
    return y/scale,truth/scale,q,fault if np.any(shift) else None



def example(base,head,seed):
    y,t,q,fault=generate(seed,nx=10)
    inputs=encode(base,head,y,q)
    return inputs,t,fault


def loss_fn(out,t,fault,mode):
    err=out-t
    w=1+ramp(len(t))
    loss=(w*err.square()).mean()
    edge=torch.diff(err,dim=1)
    loss=loss+.45*(w*edge.square()).mean()
    if fault is not None:
        loss=loss+.14*(w[:,0]*edge[:,fault-1].square()).mean()
    if mode!='broad':
        loss=loss+.85*(ramp(len(t))*band(err).square()).mean()
    return loss


@torch.no_grad()
def validation(model,examples):
    vals=[]
    for inputs,t,f in examples:
        err=model(inputs[model.mode])-t
        scale=t.square().mean()
        values=[err.square().mean(),torch.diff(err,dim=1).square().mean(),band(err)[350:].square().mean()]
        if f is not None:
            values.append(torch.diff(err,dim=1)[:,f-1].square().mean())
        vals.append(float(sum(values)/scale))
    return float(np.mean(vals))


def train(seed,steps=1400):
    torch.set_num_threads(1)
    base,head=load('physics',seed),restore(seed)
    models={}
    opts={}
    sched={}
    for mode in MODES:
        torch.manual_seed(seed)
        models[mode]=Refiner(mode)
        opts[mode]=torch.optim.AdamW(models[mode].parameters(),lr=.002,weight_decay=.001)
        sched[mode]=torch.optim.lr_scheduler.CosineAnnealingLR(opts[mode],steps,eta_min=.0001)
    val=[example(base,head,7100000+i) for i in range(16)]
    best={m:float('inf') for m in MODES}
    start=time.monotonic()
    with (ROOT/f'curve_{seed}.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['step','seconds',*MODES])
        for i in range(1,steps+1):
            inputs,t,fault=example(base,head,8000000+seed*10000+i)
            for m,model in models.items():
                opt=opts[m]
                opt.zero_grad(set_to_none=True)
                loss=loss_fn(model(inputs[m]),t,fault,m)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                opt.step()
                sched[m].step()
            if i in (1,25,steps) or i%200==0:
                scores=[]
                for m,model in models.items():
                    score=validation(model,val)
                    scores.append(round(score,6))
                    if score<best[m]:
                        best[m]=score
                        torch.save(dict(seed=seed,mode=m,step=i,weights=model.state_dict()),ROOT/f'{m}_{seed}.pt')
                row=[i,round(time.monotonic()-start,1),*scores]
                w.writerow(row)
                f.flush()
                print(row,flush=True)


if __name__=='__main__':
    train(int(sys.argv[1]))

