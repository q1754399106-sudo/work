from net101 import *
from mixed10 import mix
from scipy.signal import resample_poly
import time,csv

def sample(i):
    rng=np.random.default_rng(i+700000)
    y,t,q,rho,sigma=mix(i)
    a=inverse(len(y),*q)[0]
    if rng.random()<.24:
        # Independent narrow-band sources including near-absence of upper frequencies.
        f=torch.fft.rfftfreq(len(t),DT)
        env=torch.sigmoid((rng.uniform(15,45)-f)/rng.uniform(1.4,4.5))
        t=torch.fft.irfft(torch.fft.rfft(t,dim=0)*env[:,None],n=len(t),dim=0)
        t=t/t.std().clamp_min(1.e-5)
        noise=torch.Tensor(rng.normal(size=y.shape))
        y=a@t+noise*(a@t).std()*rng.uniform(.08,.23)
    if rng.random()<.20:
        noise=torch.Tensor(resample_poly(rng.normal(size=(251,t.shape[1])),2,axis=0,down=1)[:501])
        y=a@t+noise*(a@t).std()*rng.uniform(.10,.25)
    return y/y.std(),t/y.std(),q

def objective(net,data,weak=True):
    y,t,q=data
    z,aux=net(y,q)
    err=z-t
    hf=band(err)
    w=(.6+ramp(len(y)))/(.5+power(t).add(.002).sqrt())
    fwd=inverse(len(y),*q)[0]
    main=(w*(err.square()+1.35*hf.square())).mean()+.08*torch.diff(err,dim=1).square().mean()
    # Penalize leakage on quiet sections, including cases with almost no high band.
    main=main+.04*hf.square().mean()/(.04+band(t).square().mean())
    if not weak:return main
    # Window the reflection BEFORE propagation. Project the localized physical
    # error on the true response and its quadrature to score amplitude and phase.
    e=power(t,25).sqrt()
    ratio=e/t.std().clamp_min(.01)
    m=(torch.sigmoid((ratio-.09)*45)*torch.sigmoid((.58-ratio)*15)*ramp(len(t)))
    ref=fwd@(m*t)
    dif=fwd@(m*err)
    quad=torch.fft.irfft(-1j*torch.fft.rfft(ref,dim=0),n=len(t),dim=0)
    def window(x):return F.avg_pool1d(x.T[None],31,5,15)[0]
    strength=window(ref.square())
    den=strength+.0025
    proj=(window(dif*ref).square()+window(dif*quad).square())/den.square()
    active=strength/den
    phys=((proj+.4*window(dif.square())/den)*active).sum()/(active.sum()+1.)
    return main+.035*phys

def train(seed,variant):
    torch.manual_seed(seed)
    net=Adaptive(seed).train()
    opt=torch.optim.AdamW([dict(params=net.core.encoder.parameters(),lr=9e-6),
        dict(params=net.core.dual.parameters(),lr=2.e-5),
        dict(params=list(net.core.edge.parameters())+list(net.core.dip.parameters()),lr=6e-5),
        dict(params=list(net.core.gates.parameters())+list(net.core.noise.parameters())+[net.core.steps],lr=.00025),
        dict(params=net.mask.parameters(),lr=.004)],weight_decay=.0003,foreach=True)
    steps=450
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=3e-6)
    val=[sample(71100000+i) for i in range(15)]
    best=np.inf
    start=time.monotonic()
    with (OUT/f'{variant}_{seed}.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['step','seconds','loss','validation'])
        for i in range(1,steps+1):
            opt.zero_grad(set_to_none=True)
            loss=objective(net,sample(72000000+seed*10000+i),variant=='full')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            sched.step()
            if i in (1,25) or i%75==0:
                with torch.no_grad():
                    v=float(np.mean([float(objective(net,d)) for d in val]))
                if v<best:
                    torch.save(dict(seed=seed,variant=variant,step=i,weights=net.state_dict()),OUT/f'{variant}_{seed}.pt')
                    best=v
                row=[i,round(time.monotonic()-start,1),float(loss.detach()),v]
                w.writerow(row)
                f.flush()
                print(variant,row,flush=True)

if __name__=='__main__':
    for k in sys.argv[2:] or ['full','no_weak']:train(int(sys.argv[1]),k)
