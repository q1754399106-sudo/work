from model102 import *
from train101 import sample
from scipy.signal import lfilter,resample_poly,hilbert
import time,csv
from contextlib import ExitStack

def data(seed,i):
    k=seed*10000+i+82100000
    kind=(i*7)%20
    if kind<11:return (*sample(k),None)
    rng=np.random.default_rng(k)
    t=np.arange(501)[:,None]*DT
    nx=36
    x=np.arange(nx)[None,:]
    b=rng.normal(size=(501,1))
    f=np.fft.rfftfreq(501,DT)
    b=np.fft.irfft(np.fft.rfft(b,axis=0)*np.exp(-(f[:,None]/rng.uniform(7,14))**6),501,axis=0)
    bg=np.stack([np.interp(t[:,0]+.005*np.sin(j/13),t[:,0],b[:,0]) for j in range(nx)],1)
    bg=bg/bg.std()
    event=np.zeros_like(bg)
    if kind>=15:
        center=rng.uniform(.69,.918)+rng.uniform(-.001,.001)*(x-18)+rng.uniform(.005,.017)*np.sin(x/11+rng.uniform(0,6))
        center+=rng.uniform(-.023,.023)*(x>rng.integers(8,29))
        u=(np.pi*rng.uniform(30,43)*(t-center))**2
        event=(hilbert((1-2*u)*np.exp(-u),axis=0)*np.exp(1j*rng.uniform(-np.pi,np.pi))).real*rng.uniform(.4,1.)
    target=torch.Tensor(bg+event)
    q=(50.,50.)
    sig=inverse(501,*q)[0]@target
    noise=rng.normal(size=bg.shape)
    group=rng.integers(int(kind>=15),3)
    if group==1:noise=lfilter([1],[1,-rng.uniform(.55,.8)],noise,axis=0)
    if group==2:noise=resample_poly(noise[:251],2,1,axis=0)[:501]
    obs=sig+torch.Tensor(noise/noise.std())*sig.std()*10**(-rng.uniform(13,19)/20)
    return obs/obs.std(),target/obs.std(),q,torch.Tensor(event)/obs.std()

def loss(net,mode,y,t,q,ev,feat):
    if mode=='pruned':
        z,_=net(y,q)
        extra=0.
    else:
        x,_=Adaptive.forward(net,y,q,'no_guard')
        logits=net.detector(feat[0],mode=='full')
        z=combine(x,logits,y,feat[1])
        if ev is not None:
            label=F.max_pool1d(ev.abs().T[:,None],23,1,11)[:,0].T>.20
            weight=1+25*label.float()
            extra=.04*F.binary_cross_entropy_with_logits(logits,label.float(),weight=weight)
        else:
            extra=.01*F.softplus(-logits).mean()
    err=z-t
    hf=band(err)
    obj=err.square().mean()+1.5*hf.square().mean()+extra
    if ev is None:return obj
    active=ev.abs().sum()>0
    obj=obj+15*hf[350:].square().mean()
    if active:
        u=torch.fft.rfft(band(ev),dim=0)
        v=torch.fft.rfft(hf,dim=0)
        proj=(u.conj()*v).sum(0)/(u.abs().square().sum(0)+1e-5)
        obj=obj+.035*proj.abs().square().mean()
    else:
        obj=obj+45*hf[350:].square().mean()
    return obj

@torch.no_grad()
def prep(net,args):
    y,t,q,ev=args
    pn=net.statistics(y)[2]
    return (*args,(evidence(y,q,pn),pn))

def train(seed,steps):
    modes=['full','no_asym','pruned']
    nets=[init(seed,m) for m in modes]
    opts=[]
    for net in nets:
        params=[dict(params=net.mask.parameters(),lr=.0008)]
        if hasattr(net,'detector'):params.append(dict(params=net.detector.parameters(),lr=.016))
        opts.append(torch.optim.AdamW(params,weight_decay=.0003))
    sched=[torch.optim.lr_scheduler.CosineAnnealingLR(o,steps,eta_min=.00002) for o in opts]
    val=[prep(nets[0],data(711,i)) for i in range(20)]
    with (R/f'curve_{seed}.csv').open('w',newline='') as file:
        writer=csv.writer(file)
        writer.writerow(['step','variant','train','valid'])
        for i in range(1,steps+1):
            d=prep(nets[0],data(seed,i))
            for net,mode,opt,s in zip(nets,modes,opts,sched):
                opt.zero_grad(set_to_none=True)
                value=loss(net,mode,*d)
                value.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
                opt.step()
                s.step()
                if i%60==0 or i==steps or i==1:
                    with torch.no_grad():v=np.mean([loss(net,mode,*ex).item() for ex in val])
                    writer.writerow([i,mode,value.item(),v])
                    file.flush()
                    print(seed,i,mode,round(v,5),flush=True)
                    torch.save(net.state_dict(),W/f'{mode}_{seed}.pt')
if __name__=='__main__':train(int(sys.argv[1]),int(sys.argv[2]))
