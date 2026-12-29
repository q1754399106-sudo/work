from deep import *
import csv
import time
from scipy.signal import lfilter


def generate(seed,n=501,nx=8):
    rng=np.random.default_rng(seed)
    x=np.arange(nx)
    fault=rng.integers(1,nx)
    shift=(x>=fault)*rng.integers(-18,19) if rng.random()<.45 else 0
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
    clean=operators(n,*q)[0]@truth
    rho=rng.choice([0.,0.,0.,.55,.85])
    noise=torch.Tensor(lfilter([1],[1,-rho],rng.normal(size=ref.shape),axis=0))
    y=clean+noise*(clean.norm()/noise.norm())*10**(-rng.uniform(11,24)/20)
    scale=y.std()
    return y/scale,truth/scale,q


def sample(net,seed):
    y,t,q=generate(seed)
    return features(net,y,*q),t


@torch.no_grad()
def quality(head,val):
    scores=[]
    for x,t in val:
        e=head(x)-t
        scores.append([float(20*torch.log10(t[j:].norm()/e[j:].norm())) for j in [0,350]])
    return np.mean(scores,axis=0)


def train(seed,steps=1600):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    base=load('physics',seed)
    heads={'time':Correction('time'),'tf':Correction('tf')}
    heads['tf'].temporal.load_state_dict(heads['time'].temporal.state_dict())
    opts={k:torch.optim.AdamW(h.parameters(),lr=.0018,weight_decay=.001) for k,h in heads.items()}
    sched={k:torch.optim.lr_scheduler.CosineAnnealingLR(o,steps,eta_min=.0001) for k,o in opts.items()}
    val=[sample(base,4100000+i) for i in range(12)]
    best={k:-np.inf for k in heads}
    start=time.monotonic()
    weight=1+2*ramp(501)
    with (ROOT/f'train_{seed}.csv').open('w',newline='') as file:
        writer=csv.writer(file)
        writer.writerow(['step','mode','overall_db','deep_db','seconds'])
        for i in range(1,steps+1):
            x,t=sample(base,5000000+seed*10000+i)
            for k,h in heads.items():
                opt=opts[k]
                opt.zero_grad(set_to_none=True)
                e=h(x)-t
                loss=(weight*e.square()).mean()+.35*(weight[1:]*torch.diff(e,dim=0).square()).mean()
                loss+=.1*(weight*torch.diff(e,dim=1).square()).mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(h.parameters(),1.,error_if_nonfinite=True)
                opt.step()
                sched[k].step()
                if i in (1,25,steps) or i%200==0:
                    a,b=quality(h,val)
                    score=.3*a+.7*b
                    if score>best[k]:
                        best[k]=score
                        torch.save(dict(seed=seed,mode=k,step=i,weights=h.state_dict()),ROOT/f'{k}_{seed}.pt')
                    row=[i,k,round(float(a),4),round(float(b),4),round(time.monotonic()-start,1)]
                    print(*row,flush=True)
                    writer.writerow(row)
                    file.flush()


if __name__=='__main__':
    import sys
    train(int(sys.argv[1]))
